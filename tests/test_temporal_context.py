"""Temporal input, matched optimization, decision and persistence behavior.

Synthetic fixtures validate the pipeline, not a meteorological improvement.
"""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'train'))
import temporal_context as tc
from test_terrain_t1 import synthetic_artifacts

torch.set_num_threads(1)


def test_config(previous):
    config = json.loads(json.dumps(tc.DEFAULTS))
    for key in ['epochs', 'batch_size', 'predict_batch_size', 'min_extreme_points', 'min_score_gain']:
        config[key] = previous[key]
    return config


class TemporalTests(unittest.TestCase):
    def fixture(self):
        dem = np.arange(9, dtype=np.float32).reshape(3, 3)
        grid = np.zeros((1, 3, 3, 2), dtype=np.float32)
        base = tc.TemporalNet(grid, dem)
        return dem, grid, base

    def test_exact_lags_masks_fallback_and_no_future(self):
        times = np.array(['2024060100', '2024060101', '2024060102', '2024060103', '2024060106', '2024060107'])
        x = np.arange(len(times), dtype=np.float32)[:, None]
        w, a = tc.windows(x, times, [6, 3, 2, 1, 0], targets=times[4:])
        np.testing.assert_array_equal(w[..., 0], [[0, 3, 4, 4, 4], [1, 5, 5, 4, 5]])
        np.testing.assert_array_equal(a, [[1, 1, 0, 0, 1], [1, 0, 0, 1, 1]])
        changed = x.copy(); changed[-1] = 1000
        earlier, _ = tc.windows(changed, times, [6, 3, 2, 1, 0], targets=times[4:5])
        np.testing.assert_array_equal(earlier, w[:1])
        with self.assertRaises(ValueError): tc.windows(x, np.repeat(times[0], len(x)), [2, 1, 0])
        with self.assertRaises(ValueError): tc.windows(x, times, [2, 1, 0], targets=['2024060104'])

    def test_parity_channel_mapping_and_parameter_counts(self):
        dem, grid, base = self.fixture()
        x = np.random.default_rng(2).normal(size=(3, 5, 17, 13, 4)).astype(np.float32)
        a = np.array([[1, 1, 1, 1, 1], [0, 0, 1, 0, 1], [1, 0, 0, 0, 1]], dtype=bool)
        hours = torch.tensor([0., 3., 12.])
        with torch.no_grad():
            expected = base(torch.tensor(x[:, 2:]), hours, torch.tensor(a[:, 2:]))
            for name in tc.VARIANTS:
                model = tc.initialize_from_baseline(tc.TemporalNet(grid, dem, name), base.state_dict())
                long = len(model.lags) == 5
                actual = model(torch.tensor(x if long else x[:, 2:]), hours, torch.tensor(a if long else a[:, 2:]))
                torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)
                delta = {'control': 0, 'mask': 1152, 'history': 4608, 'history_mask': 6912}[name]
                self.assertEqual(sum(p.numel() for p in model.parameters())-sum(p.numel() for p in base.parameters()), delta)
                self.assertTrue(all(p.requires_grad for p in model.parameters()))

    def test_mask_is_binary_and_not_normalized(self):
        dem, grid, base = self.fixture()
        model = tc.initialize_from_baseline(tc.TemporalNet(grid, dem, 'history_mask'), base.state_dict())
        stats = dict(mu_x=torch.ones(4)*10, sd_x=torch.ones(4)*2)
        available = np.array([[0, 1, 0, 1, 1]], dtype=bool)
        x, h, a = tc.prepare(np.ones((1, 5, 17, 13, 4), dtype=np.float32), ['2024061600'], available, stats, 'cpu')
        captured = []
        handle = model.enc[0].register_forward_pre_hook(lambda _, inputs: captured.append(inputs[0].detach()))
        model(x, h.float(), a); handle.remove()
        np.testing.assert_array_equal(captured[0][:, 22:, 0, 0].numpy(), available[:, :-1])
        np.testing.assert_array_equal(captured[0][:, :20, 0, 0].numpy(), -4.5*np.ones((1, 20)))

    def test_training_updates_encoder_new_inputs_and_both_heads(self):
        dem, grid, base = self.fixture()
        model = tc.initialize_from_baseline(tc.TemporalNet(grid, dem, 'history_mask'), base.state_dict())
        times = np.array(['2024061400', '2024061401', '2024061402', '2024061403'])
        x = np.random.default_rng(7).normal(size=(4, 5, 17, 13, 4)).astype(np.float32)
        a = np.ones((4, 5), dtype=bool); a[0, :2] = False
        stats = dict(mu_x=torch.zeros(4), sd_x=torch.ones(4), CLIM=torch.zeros(24, 3, 3, 4), ASD=torch.ones(4))
        before = tc.predict(model, x, times, a, stats, 'cpu', 4)
        state = {k: v.clone() for k, v in model.state_dict().items()}
        cfg = dict(tc.DEFAULTS, epochs=1, batch_size=2)
        tc.fit(model, x, before+1, times, a, stats, 0, cfg, 'cpu')
        after = tc.predict(model, x, times, a, stats, 'cpu', 4)
        self.assertFalse(np.array_equal(before[..., :2], after[..., :2]))
        for key in ['enc.0.weight', 'dec_rt.0.weight', 'dec_wind.0.weight']:
            self.assertFalse(torch.equal(state[key], model.state_dict()[key]))
        self.assertGreater(torch.count_nonzero(model.enc[0].weight[:, :8]).item(), 0)
        self.assertGreater(torch.count_nonzero(model.enc[0].weight[:, 22:]).item(), 0)

    def test_synthetic_cold_starts_and_gaps_are_causal(self):
        times = np.array([t.strftime('%Y%m%d%H') for t in pd.date_range('2024-06-15 18:00', periods=30, freq='h')])
        x = np.arange(len(times), dtype=np.float32)[:, None]
        selected = times[[6, 9, 12, 15, 18, 21]]
        scenarios = tc.stress_windows(x, times, selected)
        cold = scenarios['synthetic_daily_reset_no_cache']['windows']['history_mask'][1]
        np.testing.assert_array_equal(cold[0], [0, 0, 0, 0, 1])
        np.testing.assert_array_equal(cold[1], [0, 1, 1, 1, 1])
        gap = scenarios['synthetic_gap_09_11']
        self.assertNotIn('2024061609', gap['times'])
        index = list(gap['times']).index('2024061612')
        np.testing.assert_array_equal(gap['windows']['history_mask'][1][index], [1, 0, 0, 0, 1])

    def gate_fixture(self):
        times = np.array(['2024061600', '2024061603', '2024062400', '2024062403'])
        truth = np.zeros((4, 2, 2, 4)); truth[..., :2] = [50, 280]
        truth[..., 2] = [[2, 2], [10, 10]]; truth[..., 3] = truth[..., 2]*0.5
        predictions = {}
        for name, fraction in [('baseline', .5), ('control', .6), ('mask', .7), ('history', .85), ('history_mask', .95)]:
            p = truth.copy(); p[..., :2] += [1, .1]; p[..., 2:4] *= fraction
            predictions[name] = p
        cfg = dict(tc.DEFAULTS, min_times=1, min_extreme_points=1)
        return predictions, truth, times, np.zeros_like(truth), cfg

    def test_gate_requires_both_blocks_and_advantage_over_mask(self):
        p, y, times, clim, cfg = self.gate_fixture()
        report, rows = tc.compare_predictions(p, y, times, clim, 6., cfg)
        self.assertTrue(report['metric_gate_passed']); self.assertEqual(len(rows), 10)
        saved = p['history_mask'].copy()
        p['history_mask'][2:] = p['mask'][2:]
        report, _ = tc.compare_predictions(p, y, times, clim, 6., cfg)
        self.assertFalse(report['metric_gate_passed'])
        self.assertTrue(report['block_checks'][0]['passed']); self.assertFalse(report['block_checks'][1]['passed'])
        p['history_mask'] = saved; p['history_mask'][..., 0] += 5
        report, _ = tc.compare_predictions(p, y, times, clim, 6., cfg)
        self.assertFalse(report['block_checks'][0]['rh_temperature'])

    def test_pipeline_rejection_resume_and_operational_review_preserve_sources(self):
        with tempfile.TemporaryDirectory() as td:
            data, artifacts, previous = synthetic_artifacts(Path(td)); cfg = test_config(previous)
            hashes = {str(p): tc.sha256(p) for p in artifacts.rglob('*') if p.is_file()}
            real_fit = tc.fit
            def checked_fit(model, w, y, times, *args):
                self.assertTrue(np.all(times < '2024061600'))
                return real_fit(model, w, y, times, *args)
            with patch.object(tc, 'fit', side_effect=checked_fit) as fitted:
                result = tc.run_experiment(artifacts, data, cfg)
            self.assertEqual(fitted.call_count, 12)
            self.assertFalse(result['summary']['metric_gate_passed'])
            self.assertFalse(result['summary']['accepted'])
            self.assertEqual(len(result['summary']['training_records']), 12)
            self.assertEqual(set(result['history']['scenario']), {'actual', 'synthetic_daily_reset_no_cache', 'synthetic_gap_09_11'})
            self.assertTrue((result['output_dir']/'resultado_temporal.json').is_file())
            cfg.update(operational_history_verified=True, operational_evidence='Synthetic test only; not a production verification.')
            with patch.object(tc, 'fit', side_effect=AssertionError('Should reuse')):
                again = tc.run_experiment(artifacts, data, cfg)
            self.assertEqual(again['output_dir'], result['output_dir'])
            self.assertTrue(all(r['origin'] == 'reused' for r in again['summary']['training_records']))
            for p, digest in hashes.items(): self.assertEqual(tc.sha256(p), digest)
            self.assertFalse((result['output_dir']/'submission_temporal_candidato.csv').exists())

    def test_numerical_pass_does_not_bypass_operational_check_and_export_is_separate(self):
        with tempfile.TemporaryDirectory() as td:
            data, artifacts, previous = synthetic_artifacts(Path(td)); cfg = test_config(previous)
            baseline_hash = tc.sha256(artifacts/'submission.csv')
            compare = tc.compare_predictions
            def simulated_pass(*args):
                report, rows = compare(*args)
                report['metric_gate_passed'] = True  # Exercise export path; no real gain claimed.
                return report, rows
            with patch.object(tc, 'compare_predictions', side_effect=simulated_pass):
                pending = tc.run_experiment(artifacts, data, cfg)
                self.assertFalse(pending['summary']['accepted'])
                self.assertIsNone(pending['summary']['exported_submission'])
                self.assertEqual(pending['summary']['submission_status'], 'metrics_passed_operational_or_stress_review_pending')
                cfg.update(operational_history_verified=True, operational_evidence='Synthetic export test only.')
                exported = tc.run_experiment(artifacts, data, cfg)
            self.assertEqual(len(exported['summary']['training_records']), 15)
            self.assertTrue(exported['summary']['accepted'])
            candidate = Path(exported['summary']['exported_submission']['path'])
            self.assertEqual(candidate.name, 'submission_temporal_candidato.csv')
            self.assertNotEqual(candidate, artifacts/'submission.csv')
            self.assertEqual(tc.sha256(artifacts/'submission.csv'), baseline_hash)
            self.assertTrue(all(r['origin'] == 'reused' for r in exported['summary']['training_records'][:12]))

    def test_data_hash_mismatch_blocks_training_and_verification_needs_evidence(self):
        with tempfile.TemporaryDirectory() as td:
            data, artifacts, previous = synthetic_artifacts(Path(td)); cfg = test_config(previous)
            with (data/'sample_submission.csv').open('a') as stream: stream.write('\n')
            with self.assertRaisesRegex(ValueError, 'Datos distintos'): tc.run_experiment(artifacts, data, cfg)
            self.assertFalse((artifacts/'experimentos_temporales').exists())
            cfg['operational_history_verified'] = True
            with self.assertRaisesRegex(ValueError, 'evidencia operativa'): tc.run_experiment(artifacts, data, cfg)

    def test_standalone_notebook_has_identical_source_and_no_repo_imports(self):
        notebook = json.loads((ROOT/'train/temporal_context.ipynb').read_text(encoding='utf-8'))
        namespace = {'__name__': 'standalone_temporal'}
        exec(''.join(notebook['cells'][1]['source']), namespace)
        self.assertEqual(namespace['TEMPORAL_IMPLEMENTATION'], tc.implementation_source())
        self.assertEqual(namespace['TEMPORAL_CODE_SHA256'], hashlib.sha256(tc.implementation_source().encode()).hexdigest())
        self.assertFalse(namespace['DEFAULTS']['operational_history_verified'])
        self.assertNotIn('from terrain_t2 import', namespace['TEMPORAL_IMPLEMENTATION'])
        self.assertNotIn('from wind_analysis import', namespace['TEMPORAL_IMPLEMENTATION'])
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code': compile(''.join(cell['source']), 'temporal_notebook', 'exec')
        with tempfile.TemporaryDirectory() as td:
            data, artifacts, previous = synthetic_artifacts(Path(td)); cfg = test_config(previous)
            cfg.update(run_stress_tests=False, run_submission_if_accepted=False)
            # Execute the embedded pipeline without __file__, including imported validators.
            result = namespace['run_experiment'](artifacts, data, cfg, source_sha=namespace['TEMPORAL_CODE_SHA256'])
            self.assertFalse(result['summary']['accepted'])
            self.assertTrue((result['output_dir']/'resultado_temporal.json').exists())


if __name__ == '__main__':
    unittest.main()
