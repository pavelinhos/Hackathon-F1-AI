"""Behavioral checks for calibration leakage, diagnostics and baseline integrity."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('wind_analysis', ROOT / 'train' / 'wind_analysis.py')
wind = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(wind)
wind.MODULE_SOURCE = (ROOT / 'train' / 'wind_analysis.py').read_text(encoding='utf-8').split('\nif __name__ == ')[0]


def fixture(root, fail_later=False):
    data_dir, artifacts = root / 'data', root / 'completo'
    data_dir.mkdir(); artifacts.mkdir()
    earlier = pd.date_range('2024-06-14', '2024-06-15 23:00', freq='h')
    later = pd.date_range('2024-06-16', '2024-06-30 21:00', freq='3h')
    later = later[later.day != 22]
    train_times = np.array([t.strftime('%Y%m%d%H') for t in earlier])
    times = np.array([t.strftime('%Y%m%d%H') for t in later])
    all_times = np.concatenate([train_times, times])
    training = np.zeros((len(earlier), 2, 2, 4), dtype=np.float32)
    training[..., 0] = 50; training[..., 1] = 280
    training[..., 2] = [[1, 2], [4, 6]]
    training[..., 3] = [[1, 3], [2, 1]]
    truth = np.repeat(training[:1], len(times), axis=0)
    truth[..., 0] += 2; truth[..., 1] += 1
    truth[:, 1, 1, 2] = 10
    truth[..., 2:4] += 0.2
    raw = truth.astype(np.float64).copy()
    raw[..., 0] += 0.5; raw[..., 1] += 0.1
    raw[..., 2:4] *= 0.8
    if fail_later:
        raw[times >= '2024062100', ..., 2:4] = truth[times >= '2024062100', ..., 2:4] * 1.2
    all_truth = np.concatenate([training, truth])
    np.savez_compressed(data_dir / 'train.npz', Y=all_truth, times=all_times)
    test_times = np.array(['2024070200', '2024070203'])
    np.savez_compressed(data_dir / 'test.npz', times=test_times)
    np.savez_compressed(data_dir / 'static.npz', dem=np.array([[100, 1500], [3000, 4500]]),
                        wrf_lats=np.array([-10., -9.]), wrf_lons=np.array([-78., -77.]),
                        vars=np.array(wind.VARS))
    meta = dict(variables=np.array(wind.VARS), units=np.array(['%', 'K', 'm/s', 'm/s']), quick=False)
    ens_meta = dict(meta, seeds=[0, 1, 2], weights=[1/3]*3, postprocessing='none')
    np.savez_compressed(artifacts / 'ensamble_temporal_sin_recorte.npz', pred=raw,
                        times=times, stage='temporal', **ens_meta)
    for seed in [0, 1, 2]:
        np.savez_compressed(artifacts / f'pred_temporal_seed{seed}.npz', pred=raw,
                            times=times, stage='temporal', seed=seed, **meta)
    test_raw = raw[:2].copy()
    test_raw[0, 0, 0, 0] = -35
    test_raw[1, 0, 1, 0] = 107.7
    np.savez_compressed(artifacts / 'ensamble_submission_sin_recorte.npz', pred=test_raw,
                        times=test_times, stage='submission', **ens_meta)
    ids = [f'{t}_{r:02d}_{c:02d}' for t in test_times for r in range(2) for c in range(2)]
    # Reverse the template: exporting must honor IDs, not assume flattened order.
    ids = ids[::-1]
    sample = pd.DataFrame({'id': ids, **{v: np.zeros(len(ids)) for v in wind.VARS}})
    sample.to_csv(data_dir / 'sample_submission.csv', index=False)
    values = wind.submission_values(wind.physical_prediction(test_raw), test_times, sample['id'])
    baseline = pd.DataFrame(values, columns=wind.VARS)
    baseline.insert(0, 'id', ids)
    baseline.to_csv(artifacts / 'submission.csv', index=False, float_format='%.3f')
    climatology = np.repeat(training[:1], len(times), axis=0)
    baseline_score, _ = wind.score(wind.physical_prediction(raw), truth,
                                   wind.rmse(climatology, truth))
    manifest = dict(
        quick=False, temporal_check_enabled=True,
        temporal_check={'score': baseline_score},
        protocol='split39_three_seeds_frozen_epochs_v1',
        postprocessing='rh_clip_0_100_after_ensemble_v1', seeds=[0,1,2], weights=[1/3]*3,
        source_sha256={name:wind.sha256(data_dir / name) for name in
                       ['train.npz', 'test.npz', 'static.npz', 'sample_submission.csv']},
        training_records=[dict(stage='temporal', seed=s, n_train=len(earlier)) for s in [0,1,2]])
    wind.save_json(artifacts / 'manifiesto.json', manifest)
    cfg = json.loads(json.dumps(wind.DEFAULTS))
    cfg.update(min_extreme_points=1)
    return data_dir, artifacts, raw, truth, times, climatology, cfg


class WindTests(unittest.TestCase):
    def test_calibration_preserves_direction_and_non_wind_variables(self):
        raw = np.array([[[[-35, 280, -3, 4], [107.7, 282, 0, 0]]]], dtype=float)
        original = raw.copy()
        calibrated = wind.physical_prediction(raw, 1.05)
        np.testing.assert_array_equal(raw, original)
        np.testing.assert_array_equal(calibrated[..., :2], wind.physical_prediction(raw)[..., :2])
        np.testing.assert_allclose(calibrated[..., 2:4], raw[..., 2:4] * 1.05)
        self.assertEqual(calibrated[0,0,0,2] / calibrated[0,0,0,3], -0.75)
        for factor in [0, -1, np.nan, np.inf]:
            with self.assertRaises(ValueError): wind.physical_prediction(raw, factor)

    def test_direction_wrap_and_calm_coverage(self):
        pred = np.zeros((1,1,2,4)); truth = pred.copy()
        pred[0,0,0,2:4] = [np.cos(np.deg2rad(350)), np.sin(np.deg2rad(350))]
        truth[0,0,0,2:4] = [np.cos(np.deg2rad(10)), np.sin(np.deg2rad(10))]
        fields = wind.wind_fields(pred, truth)
        result = wind.wind_metrics(fields, np.ones((1,1,2),dtype=bool))
        self.assertEqual(result['n_direction_valid'],1)
        self.assertAlmostEqual(result['mae_direction_deg'],20)
        empty = wind.wind_metrics(fields, np.zeros((1,1,2),dtype=bool))
        self.assertIsNone(empty['rmse_vector'])

    def test_opposite_seed_vectors_show_cancellation(self):
        first = np.zeros((1,1,1,4)); first[...,2] = 3
        second = first.copy(); second[...,2] = -3
        third = first.copy(); third[...,2] = 0
        ensemble = np.mean([first,second,third],axis=0)
        truth = first.copy()
        result = wind.direction_cancellation([first,second,third],ensemble,truth,
                                              {'P90':2.,'P95':4.,'P99':5.})
        self.assertEqual(result.iloc[0]['mean_seed_speed_minus_ensemble'],2.)
        self.assertTrue(pd.isna(result.loc[result['band']=='desde_P99',
                                          'mean_seed_speed_minus_ensemble'].iloc[0]))

    def test_later_labels_do_not_select_factor(self):
        with tempfile.TemporaryDirectory() as td:
            _, _, raw, truth, times, clim, cfg = fixture(Path(td))
            quantiles = {'P90':7., 'P95':8., 'P99':9.}
            first, candidates, _ = wind.calibrate_forward(raw, truth, times, clim, quantiles, cfg)
            changed = truth.copy()
            changed[times >= cfg['calibration_end'], ..., 2:4] *= 0.1
            second, altered_candidates, _ = wind.calibrate_forward(raw, changed, times, clim, quantiles, cfg)
            self.assertEqual(first['factor_selected'], second['factor_selected'])
            pd.testing.assert_frame_equal(candidates, altered_candidates)
            self.assertFalse(second['accepted'])
            self.assertEqual(second['factor_applied'],1.)

    def test_accept_and_export_with_shuffled_ids_preserving_baseline(self):
        with tempfile.TemporaryDirectory() as td:
            data, artifacts, *_, cfg = fixture(Path(td))
            before = wind.sha256(artifacts / 'submission.csv')
            result = wind.run_experiment(artifacts, data, cfg)
            self.assertTrue(result['summary']['accepted'])
            self.assertEqual(len(result['validation']),2)
            self.assertEqual(before, wind.sha256(artifacts / 'submission.csv'))
            candidate = pd.read_csv(result['summary']['exported_submission']['path'])
            baseline = pd.read_csv(artifacts / 'submission.csv')
            pd.testing.assert_frame_equal(candidate[['id','RH','T']], baseline[['id','RH','T']])
            self.assertTrue(candidate['RH'].between(0,100).all())
            self.assertEqual(result['diagnostics']['pixeles'].shape[0],8)
            self.assertEqual(len(result['diagnostics']['modelos']),20)
            self.assertTrue((result['output_dir'] / 'calibracion_viento.json').is_file())
            self.assertTrue((result['output_dir'] / 'atenuacion_ensamble.csv').is_file())

    def test_failed_forward_check_does_not_export_or_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            data, artifacts, *_, cfg = fixture(Path(td), fail_later=True)
            before = wind.sha256(artifacts / 'submission.csv')
            result = wind.run_experiment(artifacts, data, cfg)
            self.assertFalse(result['summary']['accepted'])
            self.assertIsNone(result['summary']['exported_submission'])
            self.assertFalse((result['output_dir'] / 'submission_viento_calibrado.csv').exists())
            self.assertEqual(before, wind.sha256(artifacts / 'submission.csv'))

    def test_hash_mismatch_stops_before_reports(self):
        with tempfile.TemporaryDirectory() as td:
            data, artifacts, *_, cfg = fixture(Path(td))
            with (data / 'sample_submission.csv').open('a') as stream: stream.write('\n')
            with self.assertRaisesRegex(ValueError,'Datos distintos'):
                wind.run_experiment(artifacts,data,cfg)
            self.assertFalse((artifacts / 'experimentos_viento').exists())

    def test_unmatched_baseline_csv_is_not_calibrated(self):
        with tempfile.TemporaryDirectory() as td:
            data, artifacts, *_, cfg = fixture(Path(td))
            baseline = pd.read_csv(artifacts / 'submission.csv')
            baseline.loc[0,'T'] += 10
            baseline.to_csv(artifacts / 'submission.csv',index=False,float_format='%.3f')
            before = wind.sha256(artifacts / 'submission.csv')
            with self.assertRaisesRegex(ValueError,'CSV baseline no corresponde'):
                wind.run_experiment(artifacts,data,cfg)
            self.assertEqual(before,wind.sha256(artifacts / 'submission.csv'))
            self.assertEqual(list(artifacts.rglob('submission_viento_calibrado.csv')),[])

    def test_incompatible_seed_stops_before_reports(self):
        with tempfile.TemporaryDirectory() as td:
            data, artifacts, raw, _, times, *_, cfg = fixture(Path(td))
            np.savez_compressed(artifacts / 'pred_temporal_seed0.npz', pred=raw+1, times=times,
                                stage='temporal', seed=0, quick=False, variables=wind.VARS,
                                units=['%','K','m/s','m/s'])
            with self.assertRaisesRegex(ValueError,'no reproducen'):
                wind.run_experiment(artifacts,data,cfg)

    def test_block_coverage_and_grid_validation(self):
        cfg = json.loads(json.dumps(wind.DEFAULTS))
        cfg['min_times'] = 1
        with self.assertRaises(ValueError):
            wind.forward_blocks(np.array(['2024061600','2024062100']),cfg)
        cfg['validation_ends'] = ['2024062600', '2024062100']
        with self.assertRaises(ValueError):
            wind.forward_blocks(np.array(['2024061600']),cfg)
        with tempfile.TemporaryDirectory() as td:
            _, _, raw, truth, times, clim, cfg = fixture(Path(td))
            cfg['factors'] = [1.05,1.1]
            with self.assertRaisesRegex(ValueError,'Grilla'):
                wind.calibrate_forward(raw,truth,times,clim,{'P90':7.},cfg)

    def test_generated_notebook_is_standalone(self):
        with tempfile.TemporaryDirectory() as td:
            generated = wind.build_notebook(Path(td) / 'generated.ipynb')
            # The executed scalar notebook is a retained, rejected experiment.
            # Test generation in isolation; do not require its historic outputs to be erased.
            nb = json.loads(generated.read_text(encoding='utf-8'))
            for i,c in enumerate(nb['cells']):
                if c['cell_type']=='code':
                    compile(''.join(c['source']),f'notebook_{i}','exec')
                    self.assertIsNone(c['execution_count'])
                    self.assertEqual(c['outputs'],[])
            definitions = {}
            exec(compile(''.join(nb['cells'][1]['source']), 'standalone', 'exec'), definitions)
            self.assertEqual(definitions['MODULE_SOURCE'], wind.MODULE_SOURCE)
            self.assertEqual(definitions['VERSION'], wind.VERSION)


if __name__ == '__main__':
    unittest.main()
