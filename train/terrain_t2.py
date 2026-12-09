"""T2: metric DEM gradients plus 5x5 relative height, with matched controls.

Compare the saved baseline, wind-head control, matched T1 and T2. All results are
separate from the baseline; only a passing T2 may export a candidate submission.
"""
from pathlib import Path
import argparse
import ast
import copy
import gc
import hashlib
import json
import os
import platform
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from wind_analysis import require, sha256, save_json, find_data, load_prediction, physical_prediction, rmse, score, wind_fields, wind_metrics, intensity_masks, submission_values


PROTOCOL = 'terrain_t2_relative_height5x5_matched_controls_v1'
BASE_PROTOCOL = 'split39_three_seeds_frozen_epochs_v1'
VARS = ['RH', 'T', 'U', 'V']
SEEDS = (0, 1, 2)
BASE_EPOCHS = {0: 23, 1: 21, 2: 22}
DEFAULTS = dict(relative_window=5, epochs=5, learning_rate=0.0001, weight_decay=0.0001,
                batch_size=32, predict_batch_size=64, reuse_checkpoints=True,
                validation_edges=['2024061600', '2024062400', '2024070100'],
                min_times=16, min_extreme_points=100, min_score_gain=0.0001,
                max_calm_degradation=0.01, reconstruction_atol=0.0005,
                run_submission_if_accepted=True)


def terrain_gradients(dem, lats, lons):
    """Return east/north derivatives in m/m before channel standardization."""
    z, lat, lon = (np.asarray(a, dtype=np.float64) for a in [dem, lats, lons])
    require(z.shape == (len(lat), len(lon)) and min(z.shape) >= 2,
            'DEM y ejes incompatibles')
    require(all(np.isfinite(a).all() for a in [z, lat, lon])
            and np.all(np.diff(lat) > 0) and np.all(np.diff(lon) > 0),
            'WRF debe orientarse sur a norte y oeste a este, con coordenadas finitas')
    require(np.all(np.abs(lat) < 89), 'Latitudes fuera del dominio admitido')
    radius = 6371000.0
    north = radius * np.deg2rad(lat)
    longitude_m = radius * np.deg2rad(lon)
    north_gradient = np.gradient(z, north, axis=0, edge_order=1)
    east_gradient = (np.gradient(z, longitude_m, axis=1, edge_order=1)
                     / np.cos(np.deg2rad(lat))[:, None])
    gradients = np.stack([east_gradient, north_gradient])
    means = gradients.mean(axis=(1, 2), keepdims=True)
    stds = gradients.std(axis=(1, 2), keepdims=True)
    # A constant-slope/flat synthetic terrain is valid; no division by zero.
    scales = np.where(stds > 1e-8, stds, 1.0)
    normalized = ((gradients - means) / scales).astype(np.float32)
    require(np.isfinite(normalized).all(), 'Gradientes no finitos')
    metadata = dict(order=['east', 'north'], physical_units='m/m', radius_m=radius,
                    normalization='per_channel_over_known_static_grid',
                    mean=means.ravel().tolist(), scale=scales.ravel().tolist(),
                    boundary='one_sided_first_order',
                    raw_min=gradients.min(axis=(1,2)).tolist(),
                    raw_max=gradients.max(axis=(1,2)).tolist())
    return normalized, gradients.astype(np.float32), metadata


def terrain_features(dem, lats, lons, window=5):
    """Relative height uses only the known DEM; reflect the boundary explicitly."""
    require(window == 5, 'Este protocolo T2 fija la ventana en 5x5')
    normalized_gradients, raw_gradients, gradient_info = terrain_gradients(dem,lats,lons)
    z = np.asarray(dem,dtype=np.float64)
    padded = np.pad(z,window//2,mode='reflect')
    local_mean = np.lib.stride_tricks.sliding_window_view(padded,(window,window)).mean(axis=(-2,-1))
    relative = z-local_mean
    mean,std = float(relative.mean()),float(relative.std())
    scale = std if std > 1e-8 else 1.
    normalized = np.concatenate([normalized_gradients,((relative-mean)/scale)[None].astype(np.float32)])
    raw = np.concatenate([raw_gradients,relative[None].astype(np.float32)])
    require(normalized.shape == (3,)+z.shape and np.isfinite(normalized).all(),
            'Características T2 inválidas')
    metadata = dict(order=['east','north','relative_height_5x5'], units=['m/m','m/m','m'],
                    gradients=gradient_info,
                    relative_height=dict(window=[window,window],boundary='reflect',includes_center=True,
                                         formula='DEM - neighborhood_mean',mean=mean,scale=scale,
                                         raw_min=float(relative.min()),raw_max=float(relative.max())),
                    normalization='per_channel_over_known_static_grid')
    return normalized,raw,metadata


def make_grid(static):
    glat, glon = static['gfs_lats'], static['gfs_lons']
    wlat, wlon = static['wrf_lats'], static['wrf_lons']
    require(np.all(np.diff(glat) < 0) and np.all(np.diff(glon) > 0)
            and np.all(np.diff(wlat) > 0) and np.all(np.diff(wlon) > 0),
            'Orientación de grillas incompatible con el baseline')
    require(np.allclose(np.diff(glat), np.diff(glat)[0], rtol=0, atol=1e-6)
            and np.allclose(np.diff(glon), np.diff(glon)[0], rtol=0, atol=1e-6),
            'GFS no regular')
    lat, lon = np.meshgrid(wlat, wlon, indexing='ij')
    gy = (lat - glat[0]) / (glat[-1] - glat[0]) * 2 - 1
    gx = (lon - glon[0]) / (glon[-1] - glon[0]) * 2 - 1
    grid = np.stack([gx, gy], -1)[None].astype(np.float32)
    require(np.isfinite(grid).all() and np.all(np.abs(grid) <= 1), 'WRF fuera de GFS')
    return grid


def windows(x, times):
    stamps = pd.to_datetime(times, format='%Y%m%d%H', errors='raise')
    positions = {t:i for i,t in enumerate(stamps)}
    require(len(positions) == len(times), 'Fechas duplicadas')
    out = np.empty((len(x),3) + x.shape[1:], dtype=np.float32)
    for i, stamp in enumerate(stamps):
        for j, lag in enumerate([2,1,0]):
            out[i,j] = x[positions.get(stamp - pd.Timedelta(hours=lag), i)]
    return out


class WindNet(nn.Module):
    """State keys and physical inputs match the baseline; T1 has two extras and T2 has three."""
    def __init__(self, grid, dem, gradients, extra_channels=0):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(14,64,3,padding=1), nn.GELU(),
                                 nn.Conv2d(64,64,3,padding=1), nn.GELU())
        self.static = nn.Parameter(torch.zeros(1,8,*dem.shape))
        require(extra_channels in [0,2,3], 'Solo se admiten control, T1 o T2')
        self.extra_channels = extra_channels
        def head(channels):
            return nn.Sequential(nn.Conv2d(channels,39,3,padding=1),nn.GELU(),
                                 nn.Conv2d(39,39,3,padding=1),nn.GELU(),nn.Conv2d(39,2,1))
        self.dec_rt, self.dec_wind = head(73), head(73+extra_channels)
        # Geography is derived from the official static file, never optimized.
        require(float(np.std(dem)) > 0, 'DEM constante: normalización baseline inválida')
        self.register_buffer('grid', torch.as_tensor(grid, dtype=torch.float32), persistent=False)
        self.register_buffer('dem', torch.as_tensor((dem-dem.mean())/dem.std(),
                                                    dtype=torch.float32)[None,None], persistent=False)
        self.register_buffer('gradients', torch.as_tensor(gradients, dtype=torch.float32)[None],
                             persistent=False)

    def features(self, x, hours):
        b = len(x)
        x = x.permute(0,1,4,2,3).reshape(b,12,17,13)
        angle = 2 * np.pi * hours / 24
        hh = torch.stack([torch.sin(angle),torch.cos(angle)],1)[...,None,None].expand(b,2,17,13)
        features = F.grid_sample(self.enc(torch.cat([x,hh],1)),
                                self.grid.expand(b,-1,-1,-1), mode='bilinear',
                                padding_mode='zeros', align_corners=True)
        return torch.cat([features,self.dem.expand(b,-1,-1,-1),
                          self.static.expand(b,-1,-1,-1)],1)

    def forward(self, x, hours):
        features = self.features(x,hours)
        wind_features = (torch.cat([features,self.gradients[:,:self.extra_channels].expand(len(x),-1,-1,-1)],1)
                         if self.extra_channels else features)
        return torch.cat([self.dec_rt(features),self.dec_wind(wind_features)],1).permute(0,2,3,1)


def initialize_from_baseline(model, state):
    destination = model.state_dict()
    require(set(destination) == set(state), 'Claves del checkpoint incompatibles')
    with torch.no_grad():
        for key,value in state.items():
            if key == 'dec_wind.0.weight' and model.extra_channels:
                require(value.shape == (39,73,3,3), 'Primera convolución baseline incompatible')
                destination[key].zero_()
                destination[key][:,:73].copy_(value)
            else:
                require(destination[key].shape == value.shape, f'Forma incompatible: {key}')
                destination[key].copy_(value)
    # All extra channels start at zero: T2, T1 and control have identical initial outputs.
    for name,param in model.named_parameters():
        param.requires_grad_(name.startswith('dec_wind.'))
    require(all(p.requires_grad == n.startswith('dec_wind.') for n,p in model.named_parameters()),
            'El encoder o RH/T no están congelados')
    return model


def validate_checkpoint(cache, stage, seed, mask, times, hashes, spatial_shape):
    spec = cache['specification']
    signature = hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
    require(cache['signature'] == signature, 'Firma interna de checkpoint inválida')
    expected = dict(protocol=BASE_PROTOCOL, stage=stage, seed=seed, quick=False,
                    epochs=BASE_EPOCHS[seed], schedule_epochs=25, batch_size=32,
                    max_lr=0.002, weight_decay=0.0001, architecture='split_wind',head_width=39,
                    n_train=int(mask.sum()), train_sha256=hashes['train.npz'],
                    static_sha256=hashes['static.npz'],
                    train_times_sha256=hashlib.sha256(''.join(times[mask]).encode()).hexdigest())
    require(all(spec.get(k) == v for k,v in expected.items()),
            f'Checkpoint {stage}/seed{seed} entrenado con otro protocolo o fechas')
    stats = cache['normalization']
    require(set(stats) == {'mu_x','sd_x','CLIM','ASD'}, 'Normalización incompleta')
    for key,shape in [('mu_x',(4,)),('sd_x',(4,)),('ASD',(4,)),('CLIM',(24,)+tuple(spatial_shape)+(4,))]:
        require(tuple(stats[key].shape) == shape and torch.isfinite(stats[key]).all().item(),
                f'Estadística inválida: {key}')
    require(torch.all(stats['sd_x'] > 0).item() and torch.all(stats['ASD'] > 0).item(),
            'Normalización no positiva')
    return stats


def device_stats(stats, device):
    return {key:value.to(device=device,dtype=torch.float32) for key,value in stats.items()}


def prepare(w, times, stats, device):
    x = torch.as_tensor(w,device=device,dtype=torch.float32)
    h = torch.tensor([int(t[-2:]) for t in times],device=device,dtype=torch.long)
    return (x-stats['mu_x'])/stats['sd_x'], h


def predict(model, w, times, stats, device, batch_size):
    model.eval(); output = []
    with torch.no_grad():
        for start in range(0,len(times),batch_size):
            x,h = prepare(w[start:start+batch_size],times[start:start+batch_size],stats,device)
            out = stats['CLIM'][h] + model(x,h.float()) * stats['ASD']
            output.append(out.cpu().numpy())
    result = np.concatenate(output)
    require(np.isfinite(result).all(), 'Inferencia no finita')
    return result


def fit_wind_head(model, w, y, times, stats, seed, config, device):
    frozen = {n:p.detach().cpu().clone() for n,p in model.named_parameters() if not p.requires_grad}
    torch.manual_seed(seed)
    # A local RNG gives both variants exactly the same batches, independent of initialization.
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                 lr=config['learning_rate'],weight_decay=config['weight_decay'])
    history = []
    for epoch in range(config['epochs']):
        model.train(); total = 0.; indices = rng.permutation(len(times))
        for start in range(0,len(indices),config['batch_size']):
            batch = indices[start:start+config['batch_size']]
            x,h = prepare(w[batch],times[batch],stats,device)
            target = (torch.as_tensor(y[batch],device=device,dtype=torch.float32)-stats['CLIM'][h])/stats['ASD']
            loss = F.mse_loss(model(x,h.float())[...,2:4],target[...,2:4])
            require(torch.isfinite(loss).item(), 'Pérdida no finita')
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            total += loss.item() * len(batch)
        history.append(dict(epoch=epoch+1,wind_loss=total/len(times)))
        print(f'  seed {seed} epoch {epoch+1}/{config["epochs"]}: {history[-1]["wind_loss"]:.6f}')
    for name,param in model.named_parameters():
        if name in frozen:
            require(torch.equal(frozen[name],param.detach().cpu()), f'Cambió un parámetro congelado: {name}')
    return history


def train_or_reuse(model, base_cache, base_hash, stage, variant, seed, mask, times,
                   hashes, w, y, config, directory, source_sha, device, terrain_info):
    specification = dict(protocol=PROTOCOL,stage=stage,variant=variant,seed=seed,
                         base_checkpoint_sha256=base_hash,source_sha256=source_sha,
                         config=config,terrain=terrain_info,source_data=hashes,
                         train_times_sha256=hashlib.sha256(''.join(times[mask]).encode()).hexdigest())
    signature = hashlib.sha256(json.dumps(specification,sort_keys=True).encode()).hexdigest()
    path = directory / f'{stage}_{variant}_seed{seed}.pt'
    if path.is_file() and config['reuse_checkpoints']:
        payload = torch.load(path,map_location='cpu',weights_only=True)
        require(payload['signature'] == signature, f'Checkpoint experimental incompatible: {path}')
        model.load_state_dict(payload['state_dict'],strict=True)
        # Verify that a cached experiment also retains the frozen baseline parameters.
        for name,param in model.named_parameters():
            if not name.startswith('dec_wind.'):
                require(torch.equal(param.detach().cpu(),base_cache['state_dict'][name]),
                        f'Checkpoint alteró una parte congelada: {name}')
        history, origin = payload['history'], 'reused'
        print('Checkpoint T2/T1/control reutilizado:', path)
    else:
        stats = device_stats(base_cache['normalization'],device)
        history = fit_wind_head(model,w[mask],y[mask],times[mask],stats,seed,config,device)
        payload = dict(signature=signature,specification=specification,
                       state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                       normalization=base_cache['normalization'],history=history)
        temporary = path.with_suffix('.partial')
        torch.save(payload,temporary); os.replace(temporary,path)
        origin = 'trained'
    return dict(stage=stage,variant=variant,seed=seed,origin=origin,signature=signature,
                checkpoint=str(path),history=history)


def compare_predictions(baseline, control, t1, t2, truth, times, climatology, q90, config):
    require(np.array_equal(baseline[...,:2],control[...,:2])
            and np.array_equal(baseline[...,:2],t1[...,:2])
            and np.array_equal(baseline[...,:2],t2[...,:2]), 'RH/T no coinciden con el baseline')
    edges = config['validation_edges']
    require(len(edges) >= 3 and edges == sorted(set(edges)), 'Se requieren al menos dos bloques ordenados')
    masks = [(times>=start)&(times<end) for start,end in zip(edges,edges[1:])]
    require(np.array_equal(np.sum(masks,axis=0),np.ones(len(times))), 'Cobertura de validación incorrecta')
    rows, reasons = [], []
    for (start,end),mask in zip(zip(edges,edges[1:]),masks):
        require(int(mask.sum()) >= config['min_times'], f'Pocos instantes en {start}-{end}')
        reference = rmse(climatology[mask],truth[mask])
        predictions = {'baseline':baseline[mask],'control':control[mask],'T1':t1[mask],'T2':t2[mask]}
        metrics = {}
        for name,pred in predictions.items():
            value, errors = score(pred,truth[mask],reference)
            fields = wind_fields(pred,truth[mask])
            extreme = fields['truth_speed'] >= q90
            metrics[name] = dict(score=value,rmse=errors,
                                 extreme=wind_metrics(fields,extreme),
                                 calm=wind_metrics(fields,~extreme))
            rows.append(dict(start=start,end_exclusive=end,model=name,n_times=int(mask.sum()),
                             score=value,rmse_u=float(errors[2]),rmse_v=float(errors[3]),
                             **{f'intense_{k}':v for k,v in metrics[name]['extreme'].items()},
                             **{f'calm_{k}':v for k,v in metrics[name]['calm'].items()}))
        b,c,previous,t = (metrics[k] for k in ['baseline','control','T1','T2'])
        enough = t['extreme']['n_points'] >= config['min_extreme_points'] and t['calm']['n_points'] > 0
        scores_ok = all(t['score']-m['score'] >= config['min_score_gain'] for m in [b,c,previous])
        extreme_ok = enough and all(t['extreme']['rmse_vector'] < m['extreme']['rmse_vector'] for m in [b,c,previous])
        speed_ok = enough and (t['extreme']['rmse_speed'] <= b['extreme']['rmse_speed']
                              and abs(t['extreme']['bias_speed']) <= abs(b['extreme']['bias_speed']))
        calm_ok = enough and t['calm']['rmse_vector'] <= b['calm']['rmse_vector'] * (1+config['max_calm_degradation'])
        passed = bool(scores_ok and extreme_ok and speed_ok and calm_ok)
        if not passed:
            reasons.append(dict(start=start,end_exclusive=end,score=bool(scores_ok),
                                intense_vector=bool(extreme_ok),intense_speed=bool(speed_ok),
                                calm=bool(calm_ok)))
    full_reference = rmse(climatology,truth)
    global_rows = []
    for name,pred in [('baseline',baseline),('control',control),('T1',t1),('T2',t2)]:
        value,errors = score(pred,truth,full_reference)
        global_rows.append(dict(model=name,score=value,**{f'rmse_{v}':float(e) for v,e in zip(VARS,errors)}))
    return dict(accepted=not reasons,failed_checks=reasons,
                criterion='T2 must beat saved baseline, matched control AND matched T1 in every block',
                q90_from_training=q90,global_metrics=global_rows), pd.DataFrame(rows)


def terrain_diagnostics(predictions, truth, dem, gradients, times, q90):
    rows = []
    slope = np.degrees(np.arctan(np.hypot(gradients[0],gradients[1])))
    zones = [('all',np.ones(dem.shape,dtype=bool)),('elevation_lt_2500m',dem<2500),
             ('elevation_2500_4000m',(dem>=2500)&(dem<4000)),('elevation_ge_4000m',dem>=4000),
             ('slope_lt_5deg',slope<5),('slope_5_10deg',(slope>=5)&(slope<10)),
             ('slope_ge_10deg',slope>=10),('relative_height_below_neighborhood',gradients[2]<0),
             ('relative_height_at_or_above_neighborhood',gradients[2]>=0)]
    for model,pred in predictions.items():
        fields = wind_fields(pred,truth)
        for zone,terrain_mask in zones:
            for band,mask in [('all',np.ones(fields['truth_speed'].shape,dtype=bool)),
                              ('P90',fields['truth_speed']>=q90)]:
                rows.append(dict(model=model,zone=zone,band=band,
                                 **wind_metrics(fields,mask & terrain_mask)))
    return pd.DataFrame(rows)


def export_submission(candidate, baseline, times, sample, baseline_csv, output_dir):
    baseline_hash = sha256(baseline_csv)
    expected = np.round(submission_values(baseline,times,sample['id']),3)
    existing = pd.read_csv(baseline_csv,dtype={'id':str})
    require(existing.columns.tolist() == ['id']+VARS and existing['id'].equals(sample['id'])
            and np.isfinite(existing[VARS].to_numpy()).all()
            and np.allclose(existing[VARS].to_numpy(),expected,rtol=0,atol=5e-7),
            'CSV baseline no corresponde a las predicciones archivadas')
    values = np.round(submission_values(candidate,times,sample['id']),3)
    output = pd.DataFrame(values,columns=VARS); output.insert(0,'id',sample['id'].to_numpy())
    path = output_dir / 'submission_T2_candidato.csv'
    require(path.resolve() != Path(baseline_csv).resolve(), 'No sobrescribir baseline')
    output.to_csv(path,index=False,float_format='%.3f')
    checked = pd.read_csv(path,dtype={'id':str})
    require(checked.columns.tolist() == ['id']+VARS and checked['id'].equals(sample['id'])
            and checked['RH'].between(0,100).all()
            and np.allclose(checked[VARS].to_numpy(),values,rtol=0,atol=5e-7)
            and np.array_equal(checked[['RH','T']].to_numpy(),existing[['RH','T']].to_numpy()),
            'CSV T2 inválido o RH/T diferentes')
    require(sha256(baseline_csv) == baseline_hash, 'El baseline fue modificado')
    return dict(path=str(path),sha256=sha256(path),baseline_sha256=baseline_hash,rows=len(checked))


def run_stage(stage, variants, context, config, directory, source_sha, device):
    """Train paired heads from identical, stage-correct baseline checkpoints."""
    shape = context['static']['dem'].shape
    mask = context['ttr'] < '2024061600' if stage == 'temporal' else np.ones(len(context['ttr']),dtype=bool)
    out_times = context['eval_times'] if stage == 'temporal' else context['submission_times']
    out_windows = context['eval_windows'] if stage == 'temporal' else context['submission_windows']
    baseline_raw = context[f'{stage}_raw']
    winds = {variant:np.zeros((len(out_times),)+shape+(2,),dtype=np.float64) for variant in variants}
    records, first_stats = [], None
    for seed in SEEDS:
        path = context['inputs'][f'{stage}_model{seed}']
        cache = torch.load(path,map_location='cpu',weights_only=True)
        stats_cpu = validate_checkpoint(cache,stage,seed,mask,context['ttr'],context['data_hashes'],shape)
        if first_stats is None:
            first_stats = stats_cpu
        else:
            require(all(torch.equal(first_stats[k],stats_cpu[k]) for k in first_stats),
                    'Las semillas usan normalizaciones diferentes')
        stats = device_stats(stats_cpu,device)
        reference_model = initialize_from_baseline(
            WindNet(context['grid'],context['static']['dem'],context['gradients']),cache['state_dict']).to(device)
        reproduced = predict(reference_model,out_windows,out_times,stats,device,config['predict_batch_size'])
        saved,_ = load_prediction(context['inputs'][f'{stage}_pred{seed}'],shape,stage,out_times,seed)
        maximum_error = float(np.max(np.abs(reproduced.astype(np.float64)-saved)))
        require(maximum_error <= config['reconstruction_atol'],
                f'El modelo {stage}/seed{seed} no reproduce sus predicciones: error {maximum_error}')
        del reproduced,saved,reference_model
        for variant in variants:
            print(f'{stage} / {variant} / semilla {seed}')
            extra = {'control':0,'T1':2,'T2':3}[variant]
            model = initialize_from_baseline(
                WindNet(context['grid'],context['static']['dem'],context['gradients'],extra),cache['state_dict']).to(device)
            # Check the actual augmented initialization, not just weight shapes.
            with torch.no_grad():
                x,h = prepare(out_windows[:1],out_times[:1],stats,device)
                check_model = initialize_from_baseline(
                    WindNet(context['grid'],context['static']['dem'],context['gradients']),cache['state_dict']).to(device)
                require(torch.allclose(model(x,h.float()),check_model(x,h.float()),rtol=0,atol=1e-6),
                        'La inicialización T2/T1/control cambió las predicciones baseline')
                del check_model,x,h
            record = train_or_reuse(
                model,cache,context['input_hashes'][f'{stage}_model{seed}'],stage,variant,seed,
                mask,context['ttr'],context['data_hashes'],context['wtr'],context['ytr'],config,
                directory/'modelos',source_sha,device,context['terrain_metadata'])
            prediction = predict(model,out_windows,out_times,stats,device,config['predict_batch_size'])
            # The final experiment uses the archived RH/T values, byte-for-byte.
            winds[variant] += prediction[...,2:4].astype(np.float64)/len(SEEDS)
            np.savez_compressed(directory/f'wind_{stage}_{variant}_seed{seed}.npz',
                                wind=prediction[...,2:4],times=out_times,variables=np.array(['U','V']),
                                seed=seed,stage=stage,variant=variant,protocol=PROTOCOL)
            record['baseline_reconstruction_max_error'] = maximum_error
            records.append(record)
            del model,prediction
            gc.collect()
            if device == 'cuda': torch.cuda.empty_cache()
        del cache,stats
    outputs = {}
    for variant,wind in winds.items():
        output = physical_prediction(baseline_raw)
        output[...,2:4] = wind
        require(np.array_equal(output[...,:2],physical_prediction(baseline_raw)[...,:2]),
                'RH/T no preservadas')
        outputs[variant] = output
        np.savez_compressed(directory/f'ensamble_{stage}_{variant}.npz',pred=output,
                            times=out_times,variables=np.array(VARS),protocol=PROTOCOL,
                            variant=variant,terrain_features=np.array({'control':[],'T1':['east','north'],
                                                       'T2':['east','north','relative_height_5x5']}[variant],dtype=str))
    return outputs,records,first_stats


def implementation_source():
    """Canonical module source plus the helpers actually used by the notebook."""
    path = Path(__file__)
    body = path.read_text(encoding='utf-8').split('\nif __name__ == ')[0]
    import_node = next(n for n in ast.parse(body).body if isinstance(n,ast.ImportFrom) and n.module=='wind_analysis')
    helper_names = {name.name for name in import_node.names}
    helper_file = path.with_name('wind_analysis.py').read_text(encoding='utf-8')
    helper_defs = [ast.get_source_segment(helper_file,n) for n in ast.parse(helper_file).body
                   if isinstance(n,ast.FunctionDef) and n.name in helper_names]
    require(len(helper_defs) == len(helper_names), 'Faltan funciones auxiliares para el cuaderno')
    lines = body.splitlines(keepends=True)
    body = ''.join(line for i,line in enumerate(lines,1) if not import_node.lineno <= i <= import_node.end_lineno)
    return body + '\n\n' + '\n\n'.join(helper_defs) + '\n'


def run_experiment(artifact_dir, data_dir=None, config=None, source_sha=None):
    config = json.loads(json.dumps(DEFAULTS if config is None else config))
    require(config['relative_window'] == 5 and config['epochs'] >= 1 and config['batch_size'] >= 1
            and config['predict_batch_size'] >= 1 and config['learning_rate'] > 0
            and config['weight_decay'] >= 0 and config['min_score_gain'] > 0
            and config['min_extreme_points'] > 0 and config['min_times'] > 0
            and config['max_calm_degradation'] >= 0 and config['reconstruction_atol'] > 0,
            'Configuración T2 inválida')
    if source_sha is None:
        require('__file__' in globals(), 'El notebook debe proporcionar el hash del código ejecutado')
        source_sha = hashlib.sha256(implementation_source().encode('utf-8')).hexdigest()
    require(isinstance(source_sha,str) and len(source_sha)==64
            and all(c in '0123456789abcdef' for c in source_sha),'Hash de código inválido')
    directory = Path(artifact_dir).resolve()
    require((directory/'manifiesto.json').is_file(), 'Falta manifiesto.json; usa la carpeta completo del baseline')
    manifest = json.loads((directory/'manifiesto.json').read_text(encoding='utf-8'))
    require(manifest['protocol']==BASE_PROTOCOL and manifest['postprocessing']=='rh_clip_0_100_after_ensemble_v1'
            and not manifest['quick'] and manifest['temporal_check_enabled']
            and manifest['temporal_check'] is not None and manifest['seeds']==list(SEEDS)
            and np.allclose(manifest['weights'],[1/3]*3,rtol=0,atol=1e-12),
            'Se requiere el baseline completo con recorte RH y comprobación temporal')
    paths = {name:find_data(name,data_dir) for name in ['train.npz','test.npz','static.npz','sample_submission.csv']}
    hashes = {name:sha256(path) for name,path in paths.items()}
    require(all(hashes[k]==manifest['source_sha256'][k] for k in hashes),
            'Los datos no coinciden con los hashes del baseline; no se admite omitir esta comprobación')
    with np.load(paths['train.npz'],allow_pickle=False) as data:
        xtr,ytr,ttr = data['X'],data['Y'],data['times'].astype(str)
    with np.load(paths['test.npz'],allow_pickle=False) as data:
        xte,tte = data['X'],data['times'].astype(str)
    with np.load(paths['static.npz'],allow_pickle=False) as data:
        static = {key:data[key] for key in data.files}
    require(static['vars'].astype(str).tolist()==VARS and xtr.shape==(len(ttr),17,13,4)
            and xte.shape==(len(tte),17,13,4) and ytr.shape==(len(ttr),)+static['dem'].shape+(4,),
            'Dimensiones o variables incompatibles')
    require(all(np.isfinite(a).all() for a in [xtr,xte,ytr,static['dem']])
            and np.all(ttr[1:]>ttr[:-1]) and np.all(tte[1:]>tte[:-1]) and max(ttr)<min(tte),
            'Datos no finitos, fechas duplicadas/desordenadas o test anterior a train')
    eval_mask = (ttr>='2024061600') & np.isin([int(t[-2:]) for t in ttr],range(0,24,3))
    test_mask = np.isin([int(t[-2:]) for t in tte],range(0,24,3))
    train_mask = ttr<'2024061600'
    require(train_mask.any() and eval_mask.any() and test_mask.any(),'Particiones vacías')
    eval_times,submission_times = ttr[eval_mask],tte[test_mask]
    inputs = dict(manifest=directory/'manifiesto.json',baseline_csv=directory/'submission.csv')
    for stage in ['temporal','submission']:
        inputs[stage] = directory/f'ensamble_{stage}_sin_recorte.npz'
        for seed in SEEDS:
            inputs[f'{stage}_model{seed}'] = directory/'modelos'/f'{stage}_seed{seed}.pt'
            inputs[f'{stage}_pred{seed}'] = directory/f'pred_{stage}_seed{seed}.npz'
    require(all(p.is_file() for p in inputs.values()), 'Faltan checkpoints o NPZ del baseline completo')
    input_hashes = {name:sha256(path) for name,path in inputs.items()}
    require(input_hashes['baseline_csv']==manifest['submission_sha256'],'CSV baseline distinto al manifiesto')
    temporal_raw,_ = load_prediction(inputs['temporal'],static['dem'].shape,'temporal',eval_times)
    submission_raw,_ = load_prediction(inputs['submission'],static['dem'].shape,'submission',submission_times)
    gradients,raw_gradients,terrain_metadata = terrain_features(static['dem'],static['wrf_lats'],static['wrf_lons'],config['relative_window'])
    grid = make_grid(static)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    environment = dict(python=platform.python_version(),numpy=str(np.__version__),pandas=str(pd.__version__),
                       torch=str(torch.__version__),device=device,
                       gpu=torch.cuda.get_device_name(0) if device=='cuda' else None)
    identity = dict(protocol=PROTOCOL,config=config,source_sha256=source_sha,input_sha256=input_hashes,
                    data_sha256=hashes,terrain=terrain_metadata,environment=environment)
    run_id = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    output_dir = directory/'experimentos_T2'/run_id
    (output_dir/'modelos').mkdir(parents=True,exist_ok=True)
    wtr = windows(xtr,ttr)
    combined = windows(np.concatenate([xtr,xte]),np.concatenate([ttr,tte]))
    wsubmission = combined[len(ttr):][test_mask].copy()
    del combined,xtr,xte
    context = dict(static=static,grid=grid,gradients=gradients,terrain_metadata=terrain_metadata,
                   inputs=inputs,input_hashes=input_hashes,data_hashes=hashes,ttr=ttr,ytr=ytr,wtr=wtr,
                   eval_times=eval_times,eval_windows=wtr[eval_mask],
                   submission_times=submission_times,submission_windows=wsubmission,
                   temporal_raw=temporal_raw,submission_raw=submission_raw)
    # Validate archived seeds and the baseline score before any new optimization.
    archived = [load_prediction(inputs[f'temporal_pred{s}'],static['dem'].shape,'temporal',eval_times,s)[0]
                for s in SEEDS]
    require(np.allclose(np.mean(archived,axis=0,dtype=np.float64),temporal_raw,rtol=0,atol=1e-5),
            'El ensamble temporal no coincide con las semillas guardadas')
    del archived
    cache = torch.load(inputs['temporal_model0'],map_location='cpu',weights_only=True)
    stats_cpu = validate_checkpoint(cache,'temporal',0,train_mask,ttr,hashes,static['dem'].shape)
    climatology = stats_cpu['CLIM'].numpy()[[int(t[-2:]) for t in eval_times]]
    baseline = physical_prediction(temporal_raw)
    reference_score,_ = score(baseline,ytr[eval_mask],rmse(climatology,ytr[eval_mask]))
    require(abs(reference_score-manifest['temporal_check']['score'])<=1e-7,
            'No se reproduce el score temporal del baseline')
    speed_train = np.hypot(ytr[train_mask,...,2],ytr[train_mask,...,3])
    q90 = float(np.float32(np.quantile(speed_train,0.9)))
    del cache,stats_cpu,speed_train
    print('Dispositivo:',device,'| Score baseline reproducido:',reference_score)
    print('Solo se ajusta dec_wind. Control, T1 y T2:',config['epochs'],'épocas; LR:',config['learning_rate'])
    outputs,records,_ = run_stage('temporal',['control','T1','T2'],context,config,output_dir,source_sha,device)
    report,blocks = compare_predictions(baseline,outputs['control'],outputs['T1'],outputs['T2'],ytr[eval_mask],
                                        eval_times,climatology,q90,config)
    blocks.to_csv(output_dir/'comparacion_bloques.csv',index=False)
    metrics = pd.DataFrame(report['global_metrics'])
    metrics.to_csv(output_dir/'comparacion_global.csv',index=False)
    terrain = terrain_diagnostics(dict(baseline=baseline,control=outputs['control'],T1=outputs['T1'],T2=outputs['T2']),
                                   ytr[eval_mask],static['dem'],raw_gradients,eval_times,q90)
    terrain.to_csv(output_dir/'diagnostico_terreno.csv',index=False)
    np.savez_compressed(output_dir/'caracteristicas_DEM_T2.npz',normalized=gradients,raw=raw_gradients,
                        variables=np.array(['east','north','relative_height_5x5']),units=np.array(['m/m','m/m','m']),
                        lats=static['wrf_lats'],lons=static['wrf_lons'])
    report.update(identity=identity,training_records=records,exported_submission=None,
                  limitations=[
                      'Junio ya fue consultado durante el proyecto; los bloques no son prueba ciega.',
                      'Las ganancias temporal no garantizan la transferencia a modelos full-train o a test.',
                      'Los umbrales son operativos, no una prueba de significación estadística.'])
    # Always save the temporal decision before an optional final training phase.
    report['submission_status'] = 'not_started' if report['accepted'] else 'rejected_no_export'
    save_json(output_dir/'resultado_T2.json',report)
    if report['accepted'] and config['run_submission_if_accepted']:
        final,final_records,_ = run_stage('submission',['T2'],context,config,output_dir,source_sha,device)
        sample = pd.read_csv(paths['sample_submission.csv'],dtype={'id':str})
        require(sample.columns.tolist()==['id']+VARS,'Plantilla incompatible')
        report['exported_submission'] = export_submission(final['T2'],physical_prediction(submission_raw),
                                                         submission_times,sample,inputs['baseline_csv'],output_dir)
        report['training_records'].extend(final_records)
        report['submission_status'] = 'candidate_exported_baseline_preserved'
    elif report['accepted']:
        report['submission_status'] = 'accepted_export_disabled'
    require(input_hashes=={name:sha256(path) for name,path in inputs.items()}
            and hashes=={name:sha256(path) for name,path in paths.items()},
            'Se modificaron los archivos de origen durante el experimento')
    save_json(output_dir/'resultado_T2.json',report)
    print('Decisión T2:', 'APROBADA' if report['accepted'] else 'RECHAZADA; se conserva baseline')
    print('Resultados:',output_dir)
    return dict(output_dir=output_dir,summary=report,global_metrics=metrics,blocks=blocks,terrain=terrain)


def build_notebook(destination=None):
    source = implementation_source()
    def cell(kind,text):
        value = dict(cell_type=kind,metadata={},source=text.splitlines(keepends=True))
        if kind=='code': value.update(execution_count=None,outputs=[])
        return value
    cells = [
        cell('markdown','# T2: gradientes y altura relativa del relieve para el viento\n\n'
             'El baseline sigue siendo la entrega oficial. Este cuaderno compara baseline archivado, '
             'control sin variables nuevas, T1 con gradientes y T2 con gradientes más altura relativa '
             'al promedio de una ventana 5x5 (aproximadamente 15x15 km en esta grilla). '
             'Todos los ajustes parten de los mismos checkpoints y reciben cinco épocas, LR 0.0001 '
             'y el mismo orden de muestras. No incorpora calibración escalar.\n\n'
             'Se congelan encoder, mapas estáticos y RH/T; se ajusta solo dec_wind. '
             'Los canales nuevos comienzan con pesos cero. T2 tiene 144,649 parámetros totales '
             'y 40,523 entrenables en la rama de viento. GPU recomendada.\n'),
        cell('code','import hashlib\nT2_IMPLEMENTATION = '+repr(source)+'\n'
             'T2_CODE_SHA256 = hashlib.sha256(T2_IMPLEMENTATION.encode("utf-8")).hexdigest()\n'
             'exec(compile(T2_IMPLEMENTATION, "terrain_T2_embedded", "exec"), globals())\n'),
        cell('markdown','## Configurar y ejecutar\n\n'
             'Se requieren los cuatro datos y la carpeta completo del baseline con manifiesto, '
             'NPZ y seis checkpoints. No es necesario ejecutar previamente los experimentos '
             'de calibración o T1: se calculan de nuevo los controles pareados en esta ejecución. '
             'Se lee y escribe directamente en Drive; no se descomprime ningún ZIP automáticamente.\n'),
        cell('code',"try:\n    from google.colab import drive\n"
             "except ImportError:\n    pass\nelse:\n"
             "    if not Path('/content/drive/MyDrive').is_dir():\n        drive.mount('/content/drive')\n\n"
             "drive_artifacts = Path('/content/drive/MyDrive/hackaton/completo')\n"
             "ARTIFACT_DIR = drive_artifacts if drive_artifacts.is_dir() else Path('resultado_final/completo')\n"
             "DATA_DIR = Path('/content') if Path('/content/train.npz').is_file() else None\n"
             "CONFIG = json.loads(json.dumps(DEFAULTS))\n"
             "result_T2 = run_experiment(ARTIFACT_DIR,DATA_DIR,CONFIG,source_sha=T2_CODE_SHA256)\n"),
        cell('code',"from IPython.display import display\n"
             "display(result_T2['global_metrics'].round(6))\n"
             "display(result_T2['blocks'].round(6))\n"
             "display(result_T2['terrain'].round(6))\n"
             "print(json.dumps({k:v for k,v in result_T2['summary'].items() if k not in ['identity','training_records']},indent=2))\n"),
        cell('markdown','## Decisión\n\n'
             'El canal nuevo es DEM menos la media local 5x5 incluyendo el centro, con borde '
             'reflectante, calculado en metros y estandarizado por su propia media y desviación. '
             'No se usan etiquetas para derivar ni normalizar estas características estáticas.\n\n'
             'T2 debe mejorar el score de baseline, control y T1 al menos 0.0001 en cada bloque '
             '(16–23 y 24–30 de junio). Debe reducir el RMSE vectorial intenso frente a los tres, '
             'sin empeorar rapidez ni sesgo intenso frente al baseline y con deterioro no intenso '
             'máximo de 1 %. Junio ya fue consultado; no es prueba ciega ni significación estadística.\n\n'
             'Los reportes y checkpoints nuevos se guardan en ARTIFACT_DIR/experimentos_T2. '
             'Si se acepta, se ajustan tres ramas T2 desde los modelos full-train y se exporta '
             'submission_T2_candidato.csv por separado. El baseline no se sobrescribe ni se '
             'reemplaza automáticamente como entrega oficial. Guardar este cuaderno con sus salidas '
             'en GitHub permite evaluar el resultado.\n')]
    output = Path(destination) if destination else Path(__file__).with_name('terrain_T2.ipynb')
    notebook = dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
                                             language_info=dict(name='python')),nbformat=4,nbformat_minor=4)
    output.write_bytes((json.dumps(notebook,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts',default='resultado_final/completo')
    parser.add_argument('--data-dir',default=None)
    parser.add_argument('--build-notebook',action='store_true')
    args = parser.parse_args()
    if args.build_notebook:
        print(build_notebook())
    else:
        run_experiment(args.artifacts,args.data_dir)
